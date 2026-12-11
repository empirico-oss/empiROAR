"""Baseline promotion helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from dagster import AssetsDefinition, Definitions
import polars as pl

from empiroar.testkit.core.checks.policy import OUTPUT_TYPE_DEFAULT_POLICIES
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.history_schemas import TOOL_EXECUTIONS_TABLE
from empiroar.testkit.core.interfaces import (
    BaselineKind,
    BaselineRecord,
    BaselineRegistry,
)
from empiroar.testkit.core.paths import to_upath
from empiroar.testkit.core.readers import DEFAULT_READERS, ReaderFactory, get_reader
from empiroar.testkit.core.run_metadata import (
    run_metadata_accessor,
    select_run_metadata_records,
)
from empiroar.testkit.dagster.addressing import (
    OutputAddressing,
    mark_output_retained,
)
from empiroar.testkit.dagster.baseline import baseline_record_from_handle
from empiroar.testkit.dagster.component import asset_key_from_string
from empiroar.testkit.dagster.history import DeltaHistoryStore


@dataclass(frozen=True, slots=True)
class PromoteRequest:
    asset_key: str
    kind: BaselineKind
    run_id: str
    output_type: str = "gwas_results"
    build_profile: str | None = None
    env_class: str | None = None
    commit: str | None = None
    invocation_mechanism: str | None = None
    datasets: dict[str, str] | None = None
    tolerances: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class PromoteResult:
    baseline: BaselineRecord
    output_handle: str
    retained_marker: str


@dataclass(frozen=True, slots=True)
class SkippedPromotion:
    asset_key: str
    output_type: str
    reason: str


@dataclass(frozen=True, slots=True)
class PromoteRunOutcome:
    tool_execution_count: int
    promoted: tuple[PromoteResult, ...]
    skipped: tuple[SkippedPromotion, ...]


def storage_asset_key(asset_key: str) -> str:
    """Normalize a logical or Dagster asset key to the storage/history form."""
    if "/" not in asset_key:
        return asset_key
    case_segment, _remainder = asset_key.split("/", 1)
    if "[" in asset_key or "-" in case_segment:
        return "/".join(asset_key_from_string(asset_key).path)
    return asset_key


def promote_baseline(
    request: PromoteRequest,
    *,
    baseline_registry: BaselineRegistry,
    output_addressing: OutputAddressing,
    history_store: DeltaHistoryStore | None = None,
    readers: Mapping[str, ReaderFactory] = DEFAULT_READERS,
) -> PromoteResult:
    """Resolve an output handle, retain the blob, and upsert a baselines row."""
    asset_key = storage_asset_key(request.asset_key)
    output_handle = output_addressing.locate(asset_key, request.run_id)
    if not to_upath(output_handle).is_dir():
        msg = (
            f"no output directory for asset_key={asset_key!r} run_id={request.run_id!r} "
            f"at {output_handle!r}"
        )
        raise FileNotFoundError(msg)

    reader = get_reader(request.output_type, output_handle, readers)
    # Unguarded on purpose: the marker identifies this materialization's tool
    # runs, excluding neighbouring sidecars before their environment classes
    # must agree. Promotion stamps ``env_class`` onto a baseline row that scopes
    # every future perf comparison, so a wrong-but-plausible value is worse than
    # a failed promote -- the operator can re-promote with an explicit
    # ``--env-class``.
    env_class = (
        request.env_class
        or EnvironmentClass.from_agreed_records(
            select_run_metadata_records(
                run_metadata_accessor(reader),
                output_path=reader.output_path,
            ),
            output_path=reader.output_path,
        ).name
    )

    provenance = _provenance_from_history_store(
        history_store,
        asset_key=asset_key,
        run_id=request.run_id,
    )
    build_profile = request.build_profile or provenance.get("build_profile", "dev")
    commit = request.commit or str(provenance.get("commit", ""))
    invocation_mechanism = request.invocation_mechanism or str(
        provenance.get("invocation_mechanism", "pyo3")
    )

    retained_marker = str(mark_output_retained(output_handle))
    baseline = baseline_record_from_handle(
        asset_key=asset_key,
        env_class=env_class,
        build_profile=str(build_profile),
        kind=request.kind,
        blessed_run_id=request.run_id,
        output_handle=output_handle,
        commit=commit,
        invocation_mechanism=invocation_mechanism,
        datasets=request.datasets or {},
        tolerances=request.tolerances or {},
    )
    baseline_registry.promote(baseline)
    return PromoteResult(
        baseline=baseline,
        output_handle=output_handle,
        retained_marker=retained_marker,
    )


def _provenance_from_history_store(
    history_store: DeltaHistoryStore | None,
    *,
    asset_key: str,
    run_id: str,
) -> dict[str, object]:
    if history_store is None:
        return {}
    row = history_store.lookup_tool_execution(
        asset_key=asset_key,
        run_id=run_id,
    )
    return dict(row) if row is not None else {}


def baseline_kinds_for_output_type(output_type: str) -> tuple[BaselineKind, ...]:
    """Return baseline kinds that default checks compare against for an output type."""
    policies = OUTPUT_TYPE_DEFAULT_POLICIES.get(output_type, ())
    kinds = {policy.baseline_kind for policy in policies if policy.compare_to_baseline}
    order: tuple[BaselineKind, ...] = ("correctness", "performance")
    return tuple(kind for kind in order if kind in kinds)


def resolve_output_type_from_definitions(
    definitions: Definitions,
    asset_key: str,
) -> str:
    """Resolve the primary output type for a tool asset from Dagster metadata."""
    if definitions.assets is None:
        msg = (
            f"cannot resolve output_type for asset_key={asset_key!r}: "
            "definitions has no assets"
        )
        raise ValueError(msg)

    normalized = storage_asset_key(asset_key)
    for asset in definitions.assets:
        if not isinstance(asset, AssetsDefinition):
            continue
        for key in asset.keys:
            path = "/".join(key.path)
            if path != normalized:
                continue
            metadata = asset.metadata_by_key.get(key, {})
            output_type = metadata.get("output_type")
            if output_type is None:
                msg = (
                    f"cannot resolve output_type for asset_key={asset_key!r}: "
                    "asset metadata is missing output_type"
                )
                raise ValueError(msg)
            return str(output_type)

    msg = (
        f"cannot resolve output_type for asset_key={asset_key!r}: "
        "asset not found in definitions"
    )
    raise ValueError(msg)


def _tool_executions_for_run(
    history_store: DeltaHistoryStore,
    run_id: str,
) -> pl.DataFrame:
    tool_executions = history_store.read_table(TOOL_EXECUTIONS_TABLE.name)
    if tool_executions.is_empty():
        return tool_executions
    matched = tool_executions.filter(pl.col("run_id") == run_id)
    if not matched.is_empty():
        return matched
    suffix = f"/{run_id}"
    return tool_executions.filter(pl.col("output_handle").str.ends_with(suffix))


def promote_run_tool_executions(
    run_id: str,
    *,
    definitions: Definitions,
    baseline_registry: BaselineRegistry,
    output_addressing: OutputAddressing,
    history_store: DeltaHistoryStore,
    readers: Mapping[str, ReaderFactory] = DEFAULT_READERS,
) -> PromoteRunOutcome:
    """Promote all tool execution outputs from a run to their default baseline kinds."""
    run_tools = _tool_executions_for_run(history_store, run_id)
    if run_tools.is_empty():
        return PromoteRunOutcome(tool_execution_count=0, promoted=(), skipped=())

    results: list[PromoteResult] = []
    skipped: list[SkippedPromotion] = []
    for row in run_tools.iter_rows(named=True):
        asset_key = str(row["asset_key"])
        output_type = resolve_output_type_from_definitions(definitions, asset_key)
        kinds = baseline_kinds_for_output_type(output_type)
        if not kinds:
            skipped.append(
                SkippedPromotion(
                    asset_key=asset_key,
                    output_type=output_type,
                    reason="no default baseline kinds",
                )
            )
            continue
        for kind in kinds:
            results.append(
                promote_baseline(
                    PromoteRequest(
                        asset_key=asset_key,
                        kind=kind,
                        run_id=run_id,
                        output_type=output_type,
                    ),
                    baseline_registry=baseline_registry,
                    output_addressing=output_addressing,
                    history_store=history_store,
                    readers=readers,
                )
            )
    return PromoteRunOutcome(
        tool_execution_count=run_tools.height,
        promoted=tuple(results),
        skipped=tuple(skipped),
    )
