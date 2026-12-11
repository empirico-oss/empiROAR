"""Core dependency-injection seams."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

from empiroar.testkit.core.value_objects import Assessment
import polars as pl


BaselineKind = Literal["correctness", "performance"]


@dataclass(frozen=True, slots=True)
class OutputHandle:
    """Lightweight tool-output identity passed through the IO manager.

    ``run_id`` is the *Dagster* run id: it is what ``tool_executions.run_id``
    joins to ``runs.run_id`` on, so it must stay that. The empiroar runs the tool
    reported are separate, and named by ``tool_run_ids`` -- the two are not
    interchangeable, and conflating them addresses a metadata sidecar that cannot
    exist.
    """

    root_dir: str
    output_type: str
    run_id: str
    tool_run_ids: tuple[str, ...] = ()
    tool: str = ""
    case_id: str = ""
    config_hash: str = ""
    commit: str = ""
    tool_version: str = ""
    build_profile: str = "dev"
    feature_flags: str = ""
    target_arch: str = ""
    invocation_mechanism: str = "pyo3"


@runtime_checkable
class OutputAddressing(Protocol):
    """Maps (asset_key, run_id) to a filesystem location."""

    def locate(self, asset_key: str, run_id: str) -> str:
        """Resolve the output directory for a prior materialization."""
        ...

    def allocate(self, asset_key: str, run_id: str) -> str:
        """Reserve and return the output directory for a new materialization."""
        ...


@dataclass(frozen=True)
class OutputHandleRecord:
    """Tool output identity captured at materialization."""

    run_id: str
    asset_key: str
    case_id: str
    tool: str
    config_hash: str
    commit: str
    tool_version: str
    build_profile: str
    feature_flags: str
    target_arch: str
    invocation_mechanism: str
    output_handle: str


@dataclass(frozen=True)
class MetricRecord:
    """Single metric observation for history store upsert."""

    run_id: str
    asset_key: str
    name: str
    value: float
    unit: str
    source: str
    direction: str


@dataclass(frozen=True)
class CheckResultRecord:
    """Asset-check evaluation persisted to history.

    ``metrics`` carries the numeric observations the check produced (for
    example ``max_pvalue_abs_delta``); the history store upserts them into the
    metrics table so ``testkit history``/reports expose the values, not just
    the names in ``metric_names``.
    """

    run_id: str
    check_key: str
    asset_key: str
    assessment: Assessment | None
    skip_reason: str | None
    metric_names: tuple[str, ...]
    artifact_names: tuple[str, ...]
    baseline_ref: dict[str, str] | None
    metrics: tuple[MetricRecord, ...] = ()


@dataclass(frozen=True)
class ArtifactRecord:
    """Artifact file produced by a tool asset or downstream check asset."""

    run_id: str
    producer_key: str
    name: str
    path: str
    kind: str
    mime_type: str | None


@dataclass(frozen=True)
class RunStatusRecord:
    """Run-level status and timing enriched by sensor or failure hook."""

    run_id: str
    status: str
    started_at: str
    ended_at: str | None
    duration_seconds: float | None
    retry_number: int
    case_id: str | None
    commit: str | None
    pr_number: str | None
    env_class: str | None
    build_profile: str | None
    invocation_mechanism: str | None
    labels: dict[str, str]
    failure_reason: str | None


@dataclass(frozen=True)
class FailureRecord:
    """Inline failure capture from an asset-job failure hook."""

    run_id: str
    asset_key: str | None
    case_id: str | None
    failure_reason: str
    recorded_at: str


@dataclass(frozen=True)
class BaselineRecord:
    """Blessed baseline pointer with provenance."""

    asset_key: str
    env_class: str
    build_profile: str
    kind: BaselineKind
    blessed_run_id: str
    output_handle: str
    commit: str
    invocation_mechanism: str
    datasets: dict[str, str]
    tolerances: dict[str, float]
    promoted_at: str


@dataclass(frozen=True)
class CohortFilter:
    """Selection criteria for cohort queries."""

    case_ids: tuple[str, ...] | None = None
    asset_keys: tuple[str, ...] | None = None
    env_classes: tuple[str, ...] | None = None
    build_profiles: tuple[str, ...] | None = None
    invocation_mechanisms: tuple[str, ...] | None = None
    commits: tuple[str, ...] | None = None
    labels: dict[str, str] | None = None
    status: str | None = None
    since: str | None = None
    until: str | None = None


class HistoryStore(Protocol):
    """Derived, rebuildable history store."""

    def record_output(
        self,
        handle: OutputHandleRecord,
        metrics: Sequence[MetricRecord],
    ) -> None:
        """Upsert tool execution identity and output-derived metrics."""

    def record_check(self, result: CheckResultRecord) -> None:
        """Upsert a check evaluation row."""

    def record_artifacts(self, artifacts: Sequence[ArtifactRecord]) -> None:
        """Upsert artifact rows for a run."""

    def record_failure(self, failure: FailureRecord) -> None:
        """Record an inline tool failure."""

    def upsert_run_status(self, runs: Sequence[RunStatusRecord]) -> None:
        """Idempotently upsert run status and timing."""

    def upsert_baseline(self, baseline: BaselineRecord) -> None:
        """Upsert a blessed baseline pointer."""

    def latest_runs(
        self,
        *,
        case_id: str | None = None,
        asset_key: str | None = None,
        limit: int = 10,
    ) -> pl.DataFrame:
        """Return the most recent runs, optionally scoped to a case or asset."""
        ...

    def blessed_baseline(
        self,
        *,
        asset_key: str,
        env_class: str,
        build_profile: str,
        kind: BaselineKind,
    ) -> BaselineRecord | None:
        """Resolve the blessed baseline pointer for a tool asset."""

    def metric_timeseries(
        self,
        *,
        metric: str,
        asset_key: str | None = None,
        case_id: str | None = None,
        env_class: str | None = None,
        build_profile: str | None = None,
        invocation_mechanism: str | None = None,
        commit: str | None = None,
        since: str | None = None,
    ) -> pl.DataFrame:
        """Return metric values over time with run context for plotting."""
        ...

    def select_cohort(self, cohort_filter: CohortFilter) -> pl.DataFrame:
        """Select runs matching cohort criteria for downstream analysis."""
        ...


@runtime_checkable
class BaselineRegistry(Protocol):
    """Blessed baseline pointer store keyed by tool asset."""

    def promote(self, baseline: BaselineRecord) -> None:
        """Write or replace a blessed baseline pointer with provenance."""

    def resolve(
        self,
        *,
        asset_key: str,
        env_class: str,
        build_profile: str,
        kind: BaselineKind,
    ) -> BaselineRecord | None:
        """Resolve the blessed baseline pointer for a tool asset."""


def dumps_json(payload: dict[str, Any] | None) -> str | None:
    if payload is None:
        return None
    return json.dumps(payload, sort_keys=True)
