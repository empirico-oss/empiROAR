"""Shared value objects for testkit checks and history store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


Assessment = Literal["success", "fail", "skip", "error"]
MetricDirection = Literal["lower_is_better", "higher_is_better", "neutral"]


@dataclass(frozen=True, slots=True)
class CodeVersion:
    commit: str = ""
    tool_version: str = ""
    build_profile: str = "dev"
    feature_flags: str = ""
    target_arch: str = ""
    invocation_mechanism: str = "pyo3"


@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    value: float
    unit: str | None = None
    source: str | None = None
    direction: MetricDirection | None = None


@dataclass(frozen=True, slots=True)
class CheckResult:
    assessment: (
        Assessment | None
    )  # Result of the check assessment (success, fail, skip, error)
    metrics: tuple[
        Metric, ...
    ] = ()  # Any metrics that were measured as part of the check (e.g. duration, cpu usage, etc.)
    artifacts: tuple[
        str, ...
    ] = ()  # Any artifacts that were generated as part of the check (e.g. logs, graphs, reports, etc.)
    consumed: tuple[
        str, ...
    ] = ()  # Outputs emitted by tools that were consumed by the check (e.g. roar_dataset, gwas_output)
    baseline_ref: str | None = (
        None  # A reference to a baseline result for comparison (e.g. a previous output blessed as a baseline via the promotion process)
    )
    skip_reason: str | None = (
        None  # If a check was skipped, this will contain the reason why
    )
    details: dict[str, Any] = field(
        default_factory=dict
    )  # Any additional arbitrary details about the check result

    @classmethod
    def error(
        cls,
        error: str,
        details: dict[str, Any] | None = None,
        consumed: tuple[str, ...] = (),
    ) -> "CheckResult":
        return cls(
            assessment="error",
            details={"error": error, **(details or {})},
            consumed=consumed,
        )

    @classmethod
    def fail(
        cls,
        details: dict[str, Any] | None = None,
        metrics: tuple[Metric, ...] = (),
        artifacts: tuple[str, ...] = (),
        consumed: tuple[str, ...] = (),
        baseline_ref: str | None = None,
    ) -> "CheckResult":
        return cls(
            assessment="fail",
            details=details or {},
            metrics=metrics,
            artifacts=artifacts,
            consumed=consumed,
            baseline_ref=baseline_ref,
        )

    @classmethod
    def success(
        cls,
        details: dict[str, Any] | None = None,
        metrics: tuple[Metric, ...] = (),
        artifacts: tuple[str, ...] = (),
        consumed: tuple[str, ...] = (),
        baseline_ref: str | None = None,
    ) -> "CheckResult":
        return cls(
            assessment="success",
            details=details or {},
            metrics=metrics,
            artifacts=artifacts,
            consumed=consumed,
            baseline_ref=baseline_ref,
        )

    @classmethod
    def skip(
        cls,
        skip_reason: str,
        details: dict[str, Any] | None = None,
        metrics: tuple[Metric, ...] = (),
        artifacts: tuple[str, ...] = (),
        consumed: tuple[str, ...] = (),
        baseline_ref: str | None = None,
    ) -> "CheckResult":
        return cls(
            assessment="skip",
            skip_reason=skip_reason,
            details=details or {},
            metrics=metrics,
            artifacts=artifacts,
            consumed=consumed,
            baseline_ref=baseline_ref,
        )
